#pragma once

// Zero-dependency cross-platform OpenAI v1 Chat Completions HTTP/1.1 API server
// for Daughter (CUDA C++, Raw PTX, and AVX2+FMA3+F16C CPU engines).
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (non-streaming JSON & SSE stream=true)
//   POST /v1/completions       (non-streaming JSON & SSE stream=true)
//   OPTIONS *                  (CORS preflight)

#ifdef _WIN32
  #ifndef NOMINMAX
    #define NOMINMAX
  #endif
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #include <winsock2.h>
  #include <ws2tcpip.h>
  #ifdef _MSC_VER
    #pragma comment(lib, "ws2_32.lib")
  #endif
  using SocketHandle = SOCKET;
  static constexpr SocketHandle INVALID_SOCK = INVALID_SOCKET;
  static inline void close_socket(SocketHandle s) { closesocket(s); }
#else
  #include <arpa/inet.h>
  #include <netinet/in.h>
  #include <netinet/tcp.h>
  #include <signal.h>
  #include <sys/socket.h>
  #include <sys/time.h>
  #include <unistd.h>
  using SocketHandle = int;
  static constexpr SocketHandle INVALID_SOCK = -1;
  static inline void close_socket(SocketHandle s) { close(s); }
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace daughter_api {

struct GenResult {
    int rc = 0;
    int prompt_tokens = 0;
    int completion_tokens_per_choice = 0;
    double elapsed_ms = 0.0;
    std::vector<std::string> choices; // size == batch_size (n)
    std::string error_msg;
};

using GenerateFn = std::function<GenResult(
    const std::string& prompt_utf8,
    int batch_size,
    int max_tokens,
    float temperature,
    uint64_t seed
)>;

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8000;
    std::string model_id = "daughter-eim1";
    std::string engine_name = "daughter";
    int default_max_tokens = 80;
    float default_temperature = 0.85f;
    uint64_t base_seed = 0;
};

// ============================================================================
// Minimal Spec-Compliant JSON Parser & Escaper (full UTF-8 + \uXXXX surrogate support)
// ============================================================================
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* get(const std::string& k) const {
        if (type != J_OBJ) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
};

static inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool parse(JsonVal& out) {
        skip_ws();
        if (!parse_value(out)) return false;
        skip_ws();
        return i_ == s_.size();
    }

private:
    const std::string& s_;
    size_t i_ = 0;

    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\r' || s_[i_] == '\n')) ++i_;
    }

    static bool parse_hex4(const std::string& s, size_t pos, uint32_t& out) {
        if (pos + 4 > s.size()) return false;
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[pos + k];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        if (i_ >= s_.size() || s_[i_] != '"') return false;
        ++i_;
        out.clear();
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i_ >= s_.size()) return false;
                char e = s_[i_++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(s_, i_, cp)) return false;
                        i_ += 4;
                        if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                            uint32_t lo = 0;
                            if (parse_hex4(s_, i_ + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                                i_ += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_number(double& out) {
        size_t start = i_;
        if (i_ < s_.size() && s_[i_] == '-') ++i_;
        if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) return false;
        while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
        if (i_ < s_.size() && s_[i_] == '.') {
            ++i_;
            if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) return false;
            while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
        }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) ++i_;
            if (i_ >= s_.size() || !std::isdigit(static_cast<unsigned char>(s_[i_]))) return false;
            while (i_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[i_]))) ++i_;
        }
        char* endp = nullptr;
        out = std::strtod(s_.c_str() + start, &endp);
        return endp == s_.c_str() + i_;
    }

    bool parse_value(JsonVal& out) {
        skip_ws();
        if (i_ >= s_.size()) return false;
        char c = s_[i_];
        if (c == '"') {
            out.type = JsonVal::J_STR;
            return parse_string(out.str);
        }
        if (c == '{') {
            out.type = JsonVal::J_OBJ;
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
            for (;;) {
                skip_ws();
                std::string key;
                if (!parse_string(key)) return false;
                skip_ws();
                if (i_ >= s_.size() || s_[i_] != ':') return false;
                ++i_;
                JsonVal val;
                if (!parse_value(val)) return false;
                out.obj[std::move(key)] = std::move(val);
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
                if (i_ < s_.size() && s_[i_] == '}') { ++i_; return true; }
                return false;
            }
        }
        if (c == '[') {
            out.type = JsonVal::J_ARR;
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
            for (;;) {
                JsonVal elem;
                if (!parse_value(elem)) return false;
                out.arr.push_back(std::move(elem));
                skip_ws();
                if (i_ < s_.size() && s_[i_] == ',') { ++i_; continue; }
                if (i_ < s_.size() && s_[i_] == ']') { ++i_; return true; }
                return false;
            }
        }
        if (s_.compare(i_, 4, "true") == 0)  { out.type = JsonVal::J_BOOL; out.b = true;  i_ += 4; return true; }
        if (s_.compare(i_, 5, "false") == 0) { out.type = JsonVal::J_BOOL; out.b = false; i_ += 5; return true; }
        if (s_.compare(i_, 4, "null") == 0)  { out.type = JsonVal::J_NULL; i_ += 4; return true; }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            out.type = JsonVal::J_NUM;
            return parse_number(out.num);
        }
        return false;
    }
};

static inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static inline int count_utf8_chars(const std::string& s) {
    int n = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0) != 0x80) ++n;
    }
    return n;
}

// ============================================================================
// HTTP/1.1 Socket Helpers
// ============================================================================
static inline bool send_all(SocketHandle sock, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = send(sock, data + sent, static_cast<int>(len - sent), 0);
#else
        ssize_t n = send(sock, data + sent, len - sent, 0);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

static inline bool send_str(SocketHandle sock, const std::string& s) {
    return send_all(sock, s.data(), s.size());
}

static inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

static inline std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::map<std::string, std::string> headers;
    std::string body;
};

static bool decode_chunked_body(const std::string& raw, std::string& out) {
    out.clear();
    size_t pos = 0;
    for (;;) {
        size_t nl = raw.find("\r\n", pos);
        if (nl == std::string::npos) return false;
        std::string sz_str = raw.substr(pos, nl - pos);
        size_t semi = sz_str.find(';');
        if (semi != std::string::npos) sz_str = sz_str.substr(0, semi);
        size_t chunk_sz = std::strtoull(sz_str.c_str(), nullptr, 16);
        pos = nl + 2;
        if (chunk_sz == 0) return true;
        if (pos + chunk_sz + 2 > raw.size()) return false;
        out.append(raw, pos, chunk_sz);
        pos += chunk_sz + 2;
    }
}

static bool read_http_request(SocketHandle sock, HttpRequest& req) {
    static constexpr size_t MAX_REQ_BYTES = 4 * 1024 * 1024;
    std::string buf;
    buf.reserve(4096);
    char tmp[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        int n = static_cast<int>(recv(sock, tmp, sizeof(tmp), 0));
        if (n <= 0) return false;
        buf.append(tmp, static_cast<size_t>(n));
        if (buf.size() > 65536) return false;
        hdr_end = buf.find("\r\n\r\n");
    }

    std::string hdr_block = buf.substr(0, hdr_end);
    std::string body_part = buf.substr(hdr_end + 4);

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        if (!(iss >> req.method >> req.path)) return false;
        size_t q = req.path.find('?');
        if (q != std::string::npos) req.path = req.path.substr(0, q);
    }

    size_t pos = (line_end == std::string::npos) ? hdr_block.size() : line_end + 2;
    while (pos < hdr_block.size()) {
        size_t next = hdr_block.find("\r\n", pos);
        std::string line = (next == std::string::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, next - pos);
        pos = (next == std::string::npos) ? hdr_block.size() : next + 2;
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            req.headers[to_lower_ascii(trim_ws(line.substr(0, colon)))] = trim_ws(line.substr(colon + 1));
        }
    }

    auto te_it = req.headers.find("transfer-encoding");
    bool is_chunked = (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos);

    if (is_chunked) {
        while (body_part.find("\r\n0\r\n\r\n") == std::string::npos &&
               !(body_part.size() >= 5 && body_part.compare(0, 5, "0\r\n\r\n") == 0)) {
            int n = static_cast<int>(recv(sock, tmp, sizeof(tmp), 0));
            if (n <= 0) break;
            body_part.append(tmp, static_cast<size_t>(n));
            if (body_part.size() > MAX_REQ_BYTES) return false;
        }
        if (!decode_chunked_body(body_part, req.body)) return false;
    } else {
        size_t content_len = 0;
        auto cl_it = req.headers.find("content-length");
        if (cl_it != req.headers.end()) {
            content_len = std::strtoull(cl_it->second.c_str(), nullptr, 10);
            if (content_len > MAX_REQ_BYTES) return false;
        }
        while (body_part.size() < content_len) {
            int n = static_cast<int>(recv(sock, tmp, sizeof(tmp), 0));
            if (n <= 0) return false;
            body_part.append(tmp, static_cast<size_t>(n));
        }
        req.body = body_part.substr(0, content_len);
    }
    return true;
}

static inline void send_json_response(SocketHandle sock, int status_code, const char* status_text, const std::string& json_body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json; charset=utf-8\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Connection: close\r\n"
        << "\r\n"
        << json_body;
    send_str(sock, oss.str());
}

static inline void send_openai_error(SocketHandle sock, int status_code, const char* status_text, const std::string& msg, const char* err_type = "invalid_request_error") {
    std::string body = "{\"error\":{\"message\":\"" + json_escape(msg) +
                       "\",\"type\":\"" + std::string(err_type) +
                       "\",\"param\":null,\"code\":null}}";
    send_json_response(sock, status_code, status_text, body);
}

// ============================================================================
// OpenAI Request Extraction Helpers
// ============================================================================
static std::string extract_content_text(const JsonVal& content_val) {
    if (content_val.type == JsonVal::J_STR) return content_val.str;
    if (content_val.type == JsonVal::J_ARR) {
        std::string out;
        for (const auto& part : content_val.arr) {
            const JsonVal* t = part.get("text");
            if (t && t->type == JsonVal::J_STR) out += t->str;
        }
        return out;
    }
    return "";
}

static bool extract_prompt_from_messages(const JsonVal& messages_val, std::string& prompt_out) {
    if (messages_val.type != JsonVal::J_ARR || messages_val.arr.empty()) return false;
    std::string non_sys;
    std::string sys_only;
    for (const auto& m : messages_val.arr) {
        if (m.type != JsonVal::J_OBJ) return false;
        const JsonVal* role_v = m.get("role");
        const JsonVal* content_v = m.get("content");
        std::string role = (role_v && role_v->type == JsonVal::J_STR) ? role_v->str : "user";
        std::string text = content_v ? extract_content_text(*content_v) : "";
        if (role == "system" || role == "developer") {
            sys_only += text;
        } else {
            non_sys += text;
        }
    }
    prompt_out = !non_sys.empty() ? non_sys : sys_only;
    if (prompt_out.empty()) prompt_out = "~";
    return true;
}

static void apply_stop_sequences(std::string& text, const std::vector<std::string>& stops, std::string& finish_reason) {
    finish_reason = "length";
    if (stops.empty()) return;
    size_t best_pos = std::string::npos;
    for (const auto& st : stops) {
        if (st.empty()) continue;
        size_t p = text.find(st);
        if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
            best_pos = p;
        }
    }
    if (best_pos != std::string::npos) {
        text.resize(best_pos);
        finish_reason = "stop";
    }
}

static std::vector<std::string> split_utf8_chunks(const std::string& s, int chars_per_chunk = 1) {
    std::vector<std::string> chunks;
    size_t i = 0;
    while (i < s.size()) {
        size_t start = i;
        int cnt = 0;
        while (i < s.size() && cnt < chars_per_chunk) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > s.size()) len = s.size() - i;
            i += len;
            ++cnt;
        }
        chunks.push_back(s.substr(start, i - start));
    }
    return chunks;
}

// ============================================================================
// Signal Handling & Server Main Loop
// ============================================================================
static std::atomic<bool> g_api_stop{false};
static std::atomic<int64_t> g_listen_sock_raw{-1};

static void api_signal_handler(int) {
    g_api_stop.store(true, std::memory_order_relaxed);
    int64_t raw = g_listen_sock_raw.exchange(-1, std::memory_order_acq_rel);
    if (raw != -1) {
        close_socket(static_cast<SocketHandle>(raw));
    }
}

static inline int run_openai_server(const ServerConfig& cfg, GenerateFn gen_fn) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[api] WSAStartup failed\n");
        return 1;
    }
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif
    g_api_stop.store(false, std::memory_order_relaxed);
    std::signal(SIGINT, api_signal_handler);
    std::signal(SIGTERM, api_signal_handler);

    SocketHandle listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (listen_sock == INVALID_SOCK) {
        fprintf(stderr, "[api] Failed to create TCP socket\n");
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    int opt = 1;
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (cfg.host == "0.0.0.0" || cfg.host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "[api] Invalid bind host '%s'\n", cfg.host.c_str());
        close_socket(listen_sock);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    if (bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        fprintf(stderr, "[api] Failed to bind %s:%d (port already in use?)\n", cfg.host.c_str(), cfg.port);
        close_socket(listen_sock);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    if (listen(listen_sock, 128) != 0) {
        fprintf(stderr, "[api] Failed to listen on %s:%d\n", cfg.host.c_str(), cfg.port);
        close_socket(listen_sock);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    g_listen_sock_raw.store(static_cast<int64_t>(listen_sock), std::memory_order_release);

    fprintf(stderr,
            "Daughter OpenAI v1 API server (%s) listening on http://%s:%d\n"
            "  Endpoints:\n"
            "    GET  http://%s:%d/health\n"
            "    GET  http://%s:%d/v1/models\n"
            "    POST http://%s:%d/v1/chat/completions\n"
            "    POST http://%s:%d/v1/completions\n",
            cfg.engine_name.c_str(), cfg.host.c_str(), cfg.port,
            cfg.host.c_str(), cfg.port,
            cfg.host.c_str(), cfg.port,
            cfg.host.c_str(), cfg.port,
            cfg.host.c_str(), cfg.port);
    fflush(stderr);

    std::mutex engine_mu;
    std::atomic<uint64_t> req_seq{1};
    const int64_t startup_ts = static_cast<int64_t>(std::time(nullptr));

    auto handle_client = [&](SocketHandle client) {
        int one = 1;
        setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef _WIN32
        DWORD tv = 30000;
        setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
#else
        timeval tv{30, 0};
        setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif

        HttpRequest req;
        if (!read_http_request(client, req)) {
            close_socket(client);
            return;
        }

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Access-Control-Max-Age: 86400\r\n"
                "Connection: close\r\n\r\n";
            send_str(client, resp);
            close_socket(client);
            return;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
            std::string body = "{\"status\":\"ok\",\"engine\":\"" + json_escape(cfg.engine_name) +
                               "\",\"model\":\"" + json_escape(cfg.model_id) + "\"}";
            send_json_response(client, 200, "OK", body);
            close_socket(client);
            return;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg.model_id)
                << "\",\"object\":\"model\",\"created\":" << startup_ts
                << ",\"owned_by\":\"daughter\",\"engine\":\"" << json_escape(cfg.engine_name) << "\"}]}";
            send_json_response(client, 200, "OK", oss.str());
            close_socket(client);
            return;
        }

        const bool is_chat = (req.path == "/v1/chat/completions" || req.path == "/chat/completions");
        const bool is_cmpl = (req.path == "/v1/completions" || req.path == "/completions");
        if (!is_chat && !is_cmpl) {
            send_openai_error(client, 404, "Not Found", "Unknown endpoint: " + req.path, "not_found_error");
            close_socket(client);
            return;
        }
        if (req.method != "POST") {
            send_openai_error(client, 405, "Method Not Allowed", "Expected POST for " + req.path);
            close_socket(client);
            return;
        }

        JsonVal root;
        JsonParser parser(req.body);
        if (!parser.parse(root) || root.type != JsonVal::J_OBJ) {
            send_openai_error(client, 400, "Bad Request", "Request body must be valid JSON object.");
            close_socket(client);
            return;
        }

        std::string model = cfg.model_id;
        if (const JsonVal* mv = root.get("model"); mv && mv->type == JsonVal::J_STR && !mv->str.empty()) {
            model = mv->str;
        }

        std::string prompt_utf8;
        if (is_chat) {
            const JsonVal* msgs = root.get("messages");
            if (!msgs || !extract_prompt_from_messages(*msgs, prompt_utf8)) {
                send_openai_error(client, 400, "Bad Request", "Missing or invalid 'messages' array.");
                close_socket(client);
                return;
            }
        } else {
            const JsonVal* pv = root.get("prompt");
            if (!pv) {
                prompt_utf8 = "~";
            } else if (pv->type == JsonVal::J_STR) {
                prompt_utf8 = pv->str.empty() ? "~" : pv->str;
            } else if (pv->type == JsonVal::J_ARR && !pv->arr.empty() && pv->arr[0].type == JsonVal::J_STR) {
                prompt_utf8 = pv->arr[0].str.empty() ? "~" : pv->arr[0].str;
            } else {
                send_openai_error(client, 400, "Bad Request", "Invalid 'prompt' field.");
                close_socket(client);
                return;
            }
        }

        int max_tokens = cfg.default_max_tokens;
        if (const JsonVal* mt = root.get("max_completion_tokens"); mt && mt->type == JsonVal::J_NUM) {
            max_tokens = static_cast<int>(mt->num);
        } else if (const JsonVal* mt2 = root.get("max_tokens"); mt2 && mt2->type == JsonVal::J_NUM) {
            max_tokens = static_cast<int>(mt2->num);
        }
        max_tokens = std::max(1, std::min(max_tokens, 100000));

        float temperature = cfg.default_temperature;
        if (const JsonVal* tv = root.get("temperature"); tv && tv->type == JsonVal::J_NUM) {
            temperature = std::max(0.0f, static_cast<float>(tv->num));
        }

        int n_choices = 1;
        if (const JsonVal* nv = root.get("n"); nv && nv->type == JsonVal::J_NUM) {
            n_choices = std::max(1, std::min(static_cast<int>(nv->num), 4096));
        }

        uint64_t seq_id = req_seq.fetch_add(1, std::memory_order_relaxed);
        int64_t created_ts = static_cast<int64_t>(std::time(nullptr));
        uint64_t seed = cfg.base_seed ^ (seq_id * 0x9e3779b97f4a7c15ULL) ^
                        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
        if (const JsonVal* sv = root.get("seed"); sv && sv->type == JsonVal::J_NUM) {
            seed = static_cast<uint64_t>(static_cast<int64_t>(sv->num));
        }

        std::vector<std::string> stops;
        if (const JsonVal* st = root.get("stop")) {
            if (st->type == JsonVal::J_STR) {
                if (!st->str.empty()) stops.push_back(st->str);
            } else if (st->type == JsonVal::J_ARR) {
                for (const auto& item : st->arr) {
                    if (item.type == JsonVal::J_STR && !item.str.empty()) stops.push_back(item.str);
                }
            }
        }

        bool stream = false;
        if (const JsonVal* stv = root.get("stream"); stv && stv->type == JsonVal::J_BOOL) {
            stream = stv->b;
        }
        bool include_usage = false;
        if (const JsonVal* so = root.get("stream_options"); so && so->type == JsonVal::J_OBJ) {
            if (const JsonVal* iu = so->get("include_usage"); iu && iu->type == JsonVal::J_BOOL) {
                include_usage = iu->b;
            }
        }

        GenResult res;
        {
            std::lock_guard<std::mutex> lk(engine_mu);
            res = gen_fn(prompt_utf8, n_choices, max_tokens, temperature, seed);
        }

        if (res.rc != 0) {
            send_openai_error(client, 500, "Internal Server Error",
                              res.error_msg.empty() ? "Engine generation failed." : res.error_msg,
                              "server_error");
            close_socket(client);
            return;
        }

        std::vector<std::string> finish_reasons(res.choices.size(), "length");
        int total_comp_tokens = 0;
        for (size_t i = 0; i < res.choices.size(); ++i) {
            apply_stop_sequences(res.choices[i], stops, finish_reasons[i]);
            total_comp_tokens += count_utf8_chars(res.choices[i]);
        }

        char id_buf[64];
        std::snprintf(id_buf, sizeof(id_buf), "%s-%lld-%llu",
                      is_chat ? "chatcmpl" : "cmpl",
                      static_cast<long long>(created_ts),
                      static_cast<unsigned long long>(seq_id));
        std::string req_id(id_buf);
        double tps = (res.elapsed_ms > 0.0)
            ? (static_cast<double>(n_choices) * res.completion_tokens_per_choice) / (res.elapsed_ms / 1000.0)
            : 0.0;

        if (!stream) {
            std::ostringstream oss;
            oss << "{\"id\":\"" << req_id << "\","
                << "\"object\":\"" << (is_chat ? "chat.completion" : "text_completion") << "\","
                << "\"created\":" << created_ts << ","
                << "\"model\":\"" << json_escape(model) << "\","
                << "\"choices\":[";
            for (size_t i = 0; i < res.choices.size(); ++i) {
                if (i > 0) oss << ",";
                if (is_chat) {
                    oss << "{\"index\":" << i
                        << ",\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(res.choices[i]) << "\"}"
                        << ",\"logprobs\":null"
                        << ",\"finish_reason\":\"" << finish_reasons[i] << "\"}";
                } else {
                    oss << "{\"index\":" << i
                        << ",\"text\":\"" << json_escape(res.choices[i]) << "\""
                        << ",\"logprobs\":null"
                        << ",\"finish_reason\":\"" << finish_reasons[i] << "\"}";
                }
            }
            oss << "],\"usage\":{"
                << "\"prompt_tokens\":" << res.prompt_tokens << ","
                << "\"completion_tokens\":" << total_comp_tokens << ","
                << "\"total_tokens\":" << (res.prompt_tokens + total_comp_tokens) << "},"
                << "\"timings\":{"
                << "\"generation_ms\":" << res.elapsed_ms << ","
                << "\"tokens_per_second\":" << tps << "}}";
            send_json_response(client, 200, "OK", oss.str());
        } else {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                "Connection: close\r\n\r\n";
            if (!send_str(client, sse_hdr)) { close_socket(client); return; }

            const std::string esc_model = json_escape(model);
            auto emit_sse = [&](const std::string& json_payload) -> bool {
                std::string frame = "data: " + json_payload + "\n\n";
                return send_str(client, frame);
            };

            for (size_t i = 0; i < res.choices.size(); ++i) {
                if (is_chat) {
                    std::ostringstream oss;
                    oss << "{\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                        << ",\"model\":\"" << esc_model << "\",\"choices\":[{\"index\":" << i
                        << ",\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"logprobs\":null,\"finish_reason\":null}]}";
                    if (!emit_sse(oss.str())) { close_socket(client); return; }
                }

                auto chunks = split_utf8_chunks(res.choices[i], 1);
                for (const auto& ch : chunks) {
                    std::ostringstream oss;
                    if (is_chat) {
                        oss << "{\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                            << ",\"model\":\"" << esc_model << "\",\"choices\":[{\"index\":" << i
                            << ",\"delta\":{\"content\":\"" << json_escape(ch) << "\"},\"logprobs\":null,\"finish_reason\":null}]}";
                    } else {
                        oss << "{\"id\":\"" << req_id << "\",\"object\":\"text_completion\",\"created\":" << created_ts
                            << ",\"model\":\"" << esc_model << "\",\"choices\":[{\"index\":" << i
                            << ",\"text\":\"" << json_escape(ch) << "\",\"logprobs\":null,\"finish_reason\":null}]}";
                    }
                    if (!emit_sse(oss.str())) { close_socket(client); return; }
                }

                std::ostringstream fin;
                if (is_chat) {
                    fin << "{\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created_ts
                        << ",\"model\":\"" << esc_model << "\",\"choices\":[{\"index\":" << i
                        << ",\"delta\":{},\"logprobs\":null,\"finish_reason\":\"" << finish_reasons[i] << "\"}]}";
                } else {
                    fin << "{\"id\":\"" << req_id << "\",\"object\":\"text_completion\",\"created\":" << created_ts
                        << ",\"model\":\"" << esc_model << "\",\"choices\":[{\"index\":" << i
                        << ",\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"" << finish_reasons[i] << "\"}]}";
                }
                if (!emit_sse(fin.str())) { close_socket(client); return; }
            }

            if (include_usage) {
                std::ostringstream u;
                u << "{\"id\":\"" << req_id << "\",\"object\":\"" << (is_chat ? "chat.completion.chunk" : "text_completion")
                  << "\",\"created\":" << created_ts << ",\"model\":\"" << esc_model
                  << "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
                  << ",\"completion_tokens\":" << total_comp_tokens
                  << ",\"total_tokens\":" << (res.prompt_tokens + total_comp_tokens) << "}}";
                if (!emit_sse(u.str())) { close_socket(client); return; }
            }
            send_str(client, "data: [DONE]\n\n");
        }

        close_socket(client);
    };

    std::atomic<int> active_handlers{0};
    while (!g_api_stop.load(std::memory_order_relaxed)) {
        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof(cli_addr);
        SocketHandle client = accept(listen_sock, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (client == INVALID_SOCK) {
            if (g_api_stop.load(std::memory_order_relaxed)) break;
            continue;
        }
        active_handlers.fetch_add(1, std::memory_order_relaxed);
        std::thread([&, client]() {
            handle_client(client);
            active_handlers.fetch_sub(1, std::memory_order_release);
        }).detach();
    }

    int64_t raw = g_listen_sock_raw.exchange(-1, std::memory_order_acq_rel);
    if (raw != -1) close_socket(static_cast<SocketHandle>(raw));
    for (int i = 0; i < 50 && active_handlers.load(std::memory_order_acquire) > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace daughter_api
